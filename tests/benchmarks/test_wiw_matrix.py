"""Matrix camera/video socket bridge and camera condition contracts, with no GPU inference."""

import importlib.util
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from worldaakit.contracts import Artifact, ArtifactBundle, Endpoint
from worldaakit.protocols import CAMERA_TO_VIDEO


class MatrixBridgeTest(unittest.TestCase):
    def test_matrix_native_runtime_does_not_require_worldaakit_in_model_venv(self):
        from worldaakit.models.matrix_game import MatrixGame3p5
        from worldaakit.runtime import compile_runtime

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_root = root / "matrix-source"
            runtime_root.mkdir()
            (runtime_root / "infer.py").write_text("# native entry\n")
            checkpoint = root / "matrix.safetensors"
            checkpoint.write_bytes(b"fixture")
            wan_dir = root / "wan"
            da3_dir = root / "da3"
            wan_dir.mkdir()
            da3_dir.mkdir()
            adapter = MatrixGame3p5({
                "runtime_root": str(runtime_root),
                "checkpoint": str(checkpoint),
                "wan_dir": str(wan_dir),
                "da3_dir": str(da3_dir),
                "environment": sys.prefix,
            })

            compiled = compile_runtime(adapter)

        requirement = compiled.requirements["runtime-matrix-game-3.5-base"]
        self.assertEqual(requirement["kind"], "venv")
        self.assertFalse(compiled.execution)
        self.assertFalse(any("Worker runtime cannot import worldaakit" in check
                             for check in requirement.get("python_checks", ())))

    def test_registry_binds_camera_model_only_to_matrix_benchmarks(self):
        from worldaakit._engine.planner import Planner
        from worldaakit.registry import Registry

        registry = Registry.discover(strict=True)
        model = registry.model("matrix-game-3.5-base").spec()
        for task in ("ar", "ignav", "aeqa", "manipulation"):
            benchmark = registry.benchmark(f"matrix-world-in-world-{task}").spec()
            decision = Planner().plan(model, benchmark)
            self.assertNotEqual(decision.status, "not_applicable")
            self.assertEqual(decision.binding.endpoint, "camera")
        self.assertEqual(Planner().plan(model, registry.benchmark("world-in-world-ar").spec()).status,
                         "not_applicable")

    def test_matrix_runner_uses_adapter_owned_solver_seam_and_historical_seed(self):
        from worldaakit.benchmarks.world_in_world_ar import MatrixWorldInWorldAR

        adapter = MatrixWorldInWorldAR({"workers": 1, "vllm_hosts": ["127.0.0.1:8000"],
                                       "sam2_host": "127.0.0.1:6001"})
        case = next(adapter.cases(None))
        argv = adapter.solver_command(case, "matrix-sample", Path("/private/source"), "127.0.0.1:6022")
        self.assertEqual(case.parameters, {"seed": 3407, "steps": 25, "cfg_scale": 5.0})
        self.assertTrue(Path(argv[1]).is_file())
        self.assertEqual(argv[argv.index("--task") + 1], "AR")
        self.assertIn("--sam2_host", argv)
        self.assertNotIn("-m", argv)
        self.assertEqual(argv[argv.index("--world_model_type") + 1], "camera")
        with self.assertRaisesRegex(ValueError, "480"):
            MatrixWorldInWorldAR({"workers": 1, "frame_size": [320, 320]})

    def test_three_matrix_examples_bind_to_camera_protocol(self):
        from worldaakit.suite import load_suite
        from worldaakit._engine.planner import Planner
        from worldaakit.registry import Registry

        examples = Path(__file__).resolve().parents[2] / "examples" / "world-in-world"
        variables = {"WIW_MATRIX_RUNTIME": "/source/Matrix-Game-3.5", "WIW_MATRIX_CHECKPOINT": "/models/matrix.safetensors",
                     "WIW_MATRIX_WAN_DIR": "/models/Wan2.2", "WIW_MATRIX_DA3_DIR": "/models/DA3",
                     "WIW_MATRIX_ENV": "matrix-env", "WIW_MODEL_GPUS": "1", "WIW_SIM_GPU": "0",
                     "WIW_DATA_ROOT": "/data/wiw", "WIW_HABITAT_ENV": "habitat-env",
                     "WIW_VLLM_HOST": "planner:8000", "WIW_SAM2_HOST": "sam:6001",
                     "WIW_GROUNDING_SAM2_HOST": "ground:6002", "WIW_JUDGE_HOST": "judge:8000",
                     "WIW_OUTPUT_ROOT": "/tmp/wiw-matrix-fixture"}
        registry = Registry.discover(strict=True)
        with patch.dict(os.environ, variables):
            for task in ("ar", "ignav", "aeqa"):
                suite = load_suite(examples / f"matrix-{task}.yaml")
                pair = suite.runs[0]
                self.assertEqual(pair.model.id, "matrix-game-3.5-base")
                self.assertEqual(pair.model.endpoint, "camera")
                self.assertEqual(pair.benchmark.id, f"matrix-world-in-world-{task}")
                decision = Planner().plan(registry.model(pair.model.id).spec(),
                                          registry.benchmark(pair.benchmark.id).spec())
                self.assertNotEqual(decision.status, "not_applicable")

    def test_matrix_example_runner_plans_without_gpu(self):
        examples = Path(__file__).resolve().parents[2] / "examples" / "world-in-world"
        with tempfile.TemporaryDirectory() as directory:
            environment = {**os.environ, "WORLDAAKIT_PYTHON": sys.executable,
                           "PYTHONPATH": str(examples.parents[1] / "src"),
                           "WIW_MATRIX_RUNTIME": "/source/Matrix-Game-3.5",
                           "WIW_MATRIX_CHECKPOINT": "/models/matrix.safetensors",
                           "WIW_MATRIX_WAN_DIR": "/models/Wan2.2", "WIW_MATRIX_DA3_DIR": "/models/DA3",
                           "WIW_MATRIX_ENV": "matrix-env", "WIW_MODEL_GPUS": "1", "WIW_SIM_GPU": "0",
                           "WIW_DATA_ROOT": "/data/wiw", "WIW_HABITAT_ENV": "habitat-env",
                           "WIW_VLLM_HOST": "planner:8000", "WIW_SAM2_HOST": "sam:6001",
                           "WIW_GROUNDING_SAM2_HOST": "ground:6002", "WIW_JUDGE_HOST": "judge:8000",
                           "WIW_OUTPUT_ROOT": directory}
            for task in ("ar", "ignav", "aeqa"):
                with self.subTest(task=task):
                    process = subprocess.run(["bash", str(examples / "matrix-run.sh"), task, "plan"],
                                             cwd=examples.parents[1], env=environment, text=True,
                                             capture_output=True, timeout=30)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    self.assertIn(f"matrix-world-in-world-{task}", process.stdout)

    def test_camera_artifact_reaches_model_and_85_frames_become_14(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_bridge import MatrixWorldModelBridge

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "candidate"
            target.mkdir()
            camera = target / "matrix_camera.npz"
            poses = np.repeat(np.eye(4)[None], 85, axis=0)
            intrinsics = np.repeat(np.array([[500., 500., 240., 240.]]), 85, axis=0)
            np.savez(camera, extrinsics_c2w=poses, intrinsics=intrinsics)
            image = np.zeros((3, 480, 480), dtype=np.uint8)
            requests = []

            def invoke(request):
                requests.append(request)
                video = target / "native.mp4"
                video.write_bytes(b"fixture")
                return ArtifactBundle(request.case_id, {"video": Artifact.file("core.video", video)},
                                      request_id=request.id, provenance={"model": "matrix-game-3.5-base"})

            model = SimpleNamespace(
                binding=SimpleNamespace(inputs={"image": "image", "prompt": "prompt", "camera": "camera"},
                                        outputs={"video": "video"}),
                endpoint=Endpoint.from_value(CAMERA_TO_VIDEO, id="camera"), invoke=invoke,
            )
            bridge = MatrixWorldModelBridge(model, case=SimpleNamespace(id="ep-1"),
                                            parameters={"seed": 3407}, task_type="navigation",
                                            work_dir=root)
            frame = np.zeros((704, 1280, 3), dtype=np.uint8)
            with patch("worldaakit.benchmarks._backends.world_in_world.matrix_bridge.read_video_frames",
                       return_value=[frame] * 85):
                reply = bridge.handle({"b_action": [[4, 1]], "save_dirs": [str(target)],
                                       "b_image": [image], "camera_paths": [str(camera)],
                                       "prompts": ["move forward"]})
            self.assertEqual(reply["pred_frames"].shape, (1, 14, 3, 480, 480))
            np.testing.assert_allclose(requests[0].inputs["camera"].data["extrinsics_c2w"], poses)
            np.testing.assert_allclose(requests[0].inputs["camera"].data["intrinsics"], intrinsics)
            self.assertEqual(requests[0].inputs["prompt"].data, "move forward")
            self.assertEqual(requests[0].parameters, {"seed": 3407})

    def test_native_video_resize_matches_historical_opencv_cubic(self):
        import cv2
        from worldaakit.benchmarks._backends.world_in_world.matrix_bridge import matrix_video_to_solver_frames

        gradient = np.zeros((704, 1280, 3), dtype=np.uint8)
        gradient[:, :, 0] = np.arange(1280, dtype=np.uint16)[None] % 251
        gradient[:, :, 1] = np.arange(704, dtype=np.uint16)[:, None] % 239
        frames = matrix_video_to_solver_frames([gradient] * 85, (480, 480))
        expected = cv2.resize(gradient, (480, 480), interpolation=cv2.INTER_CUBIC)
        self.assertTrue(np.array_equal(frames[0].transpose(1, 2, 0), expected))

    def test_solver_side_wire_preserves_camera_and_prompt(self):
        from worldaakit.benchmarks._backends.world_in_world import matrix_camera

        entry = Path(__file__).resolve().parents[2] / "src" / "worldaakit" / "benchmarks" / "_backends" / "world_in_world" / "matrix_solver_entry.py"
        spec = importlib.util.spec_from_file_location("wiw_matrix_entry_fixture", entry)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"matrix_camera": matrix_camera}):
            spec.loader.exec_module(module)

        class Socket:
            request = None
            response = bytearray()

            def sendall(self, data):
                self.request = pickle.loads(data[4:])
                reply = pickle.dumps({"pred_frames": "native reply"})
                self.response = bytearray(struct.pack(">I", len(reply)) + reply)

            def recv(self, count):
                chunk = self.response[:count]
                del self.response[:count]
                return bytes(chunk)

        socket = Socket()
        solver = SimpleNamespace(igenex_sock=socket, args=SimpleNamespace(world_model_name="worldaakit"),
                                 connect_to_WM_server=lambda: None)
        result = module.send_matrix_request(solver, actions=[[4, 1]], save_dirs=["/tmp/candidate"],
                                            images=np.zeros((1, 3, 2, 2), dtype=np.uint8),
                                            cameras=["/tmp/camera.npz"], prompts=["forward"])
        self.assertEqual(result["pred_frames"], "native reply")
        self.assertEqual(socket.request["camera_paths"], ["/tmp/camera.npz"])
        self.assertEqual(socket.request["prompts"], ["forward"])

    def test_matrix_cubemap_projection_matches_historical_sensor_size(self):
        from worldaakit.benchmarks._backends.world_in_world import matrix_camera

        entry = Path(__file__).resolve().parents[2] / "src" / "worldaakit" / "benchmarks" / "_backends" / "world_in_world" / "matrix_solver_entry.py"
        spec = importlib.util.spec_from_file_location("wiw_matrix_entry_projection_fixture", entry)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"matrix_camera": matrix_camera}):
            spec.loader.exec_module(module)

        calls = []
        projection_module = SimpleNamespace(
            get_cubemap_projections=lambda img_h=512, img_w=512: calls.append((img_h, img_w)) or (img_h, img_w)
        )
        with module.match_cubemap_projection_size(projection_module, 256):
            self.assertEqual(projection_module.get_cubemap_projections(), (256, 256))
        self.assertEqual(calls, [(256, 256)])
        self.assertEqual(projection_module.get_cubemap_projections(), (512, 512))

    def test_rejects_missing_camera_without_model_call(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_bridge import MatrixWorldModelBridge

        model = SimpleNamespace(invoke=lambda _: self.fail("must not invoke"))
        with tempfile.TemporaryDirectory() as directory:
            bridge = MatrixWorldModelBridge(model, case=SimpleNamespace(id="ep-1"), parameters={},
                                            task_type="navigation", work_dir=directory)
            with self.assertRaisesRegex(ValueError, "camera_paths"):
                bridge.handle({"b_action": [[4, 1]], "save_dirs": [directory]})


class MatrixCameraTest(unittest.TestCase):
    def test_candidate_camera_replays_actions_and_restores_simulator(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_camera import candidate_camera

        class State:
            def __init__(self):
                sensor = type("Sensor", (), {})()
                sensor.position = np.array([0., 0., 0.])
                sensor.rotation = type("Rotation", (), {"components": [1., 0., 0., 0.]})()
                self.sensor_states = {"rgb_sensor": sensor}

        class Agent:
            def __init__(self):
                self.state = State()

            def get_state(self):
                return self.state

            def set_state(self, state, reset_sensors=False):
                self.state = state

        class Sim:
            def __init__(self):
                self.agent = Agent()
                self.actions = []

            def get_agent(self, index):
                self.assert_index = index
                return self.agent

            def step(self, action):
                self.actions.append(action)
                self.agent.state.sensor_states["rgb_sensor"].position[0] += .2

        sim = Sim()
        anchor = np.zeros((480, 480, 3), dtype=np.uint8)
        camera, intrinsics, trace = candidate_camera(sim, [2, 1], [1],
                                                       anchor_image=anchor, hfov_degrees=90, task="ar")
        self.assertEqual(camera.shape, (85, 4, 4))
        self.assertEqual(intrinsics.shape, (85, 4))
        self.assertEqual(trace["future_action_ids"], [1] * 13)
        self.assertEqual(len(sim.actions), 14)
        self.assertEqual(sim.agent.get_state().sensor_states["rgb_sensor"].position[0], 0.)

    def test_habitat_basis_and_85_to_14_endpoints(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_camera import (
            habitat_sensor_c2w, interpolate_action_poses, solver_sample_indices,
        )

        first = habitat_sensor_c2w([2, 0, 3], [1, 0, 0, 0])
        self.assertTrue(np.array_equal(first[:3, :3], np.diag([1, -1, -1])))
        endpoints = np.repeat(first[None], 14, axis=0)
        endpoints[:, 0, 3] += np.arange(14, dtype=float) * .2
        dense, sample = interpolate_action_poses(endpoints)
        self.assertEqual(dense.shape, (85, 4, 4))
        self.assertEqual(sample.tolist(), solver_sample_indices().tolist())
        self.assertTrue(np.allclose(dense[0], np.eye(4), atol=1e-6))
        self.assertTrue(np.allclose(dense[sample, 0, 3], np.arange(14) * .2))

    def test_action_split_preserves_historical_ar_and_aeqa_stop(self):
        from worldaakit.benchmarks._backends.world_in_world.matrix_camera import candidate_actions

        initial, future = candidate_actions([2, 1, 3], [1, 3], task="ar")
        self.assertEqual(initial, [2])
        self.assertEqual(future[:2], [1, 3])
        self.assertEqual(future[2:], [1] * 11)
        initial, future = candidate_actions([2, 1, 4], [1, 4], task="aeqa")
        self.assertEqual(initial, [2])
        self.assertEqual(future, [1] + [4] * 12)
        initial, future = candidate_actions([2, 1, 4], [1, 4], task="ignav")
        self.assertEqual(initial, [2])
        self.assertEqual(future, [1] * 13)


if __name__ == "__main__":
    unittest.main()
